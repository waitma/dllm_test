"""Run the existing full generation benchmarks with the frozen V12 CADD model.

Activate pllm, then use protenix_abtcr/bin/python -B THIS_FILE --run ABS
--action check|prepare|run|score. No training or remote submission is performed.
Original benchmark readers and scorers remain unchanged. Native CADD decoding
is a declared model-specific protocol, not an AirGen decoder reproduction.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0, str(ROOT))
SNAPSHOT = ROOT / 'output/downstream_generation/v12_diffusion18000_continuous_local_20261118/checkpoint'
CDR_READER = ROOT / 'output/downstream_generation/diffusion_cdr_v7_75m_best32500_20261028/airgen_evaluate.py'
PAIR_DATA = ROOT / 'data/downstream/comp_chain/test_data_oas_holdout.csv'
TCR_DATA = ROOT / 'downstream/benchmark/data/tcr_generation_bench/eval_conditional.json'
TASKS = ('kong', 'sab23', 'pairing', 'tcr-benchmark14', 'tcr-held20', 'chimera-imgt')
MODES = ('continuous_on', 'continuous_off')
EXPECTED_SHA = '88f5339d8d13f62372e29a479851c3bc9f3ffa514593c645528f94a76bb61ae7'


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def reader():
    spec = importlib.util.spec_from_file_location('v12_existing_cdr_reader', CDR_READER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def datasets():
    import pandas as pd
    from downstream.benchmark.ab_antigen import chimera_h3
    cdr = reader()
    data, files = {}, {}
    for task in ('kong', 'sab23'):
        data[task], hashes = cdr.records(task)
        files.update(hashes)
    assert Counter(r['mode'] for r in data['kong']) == {k: 3127 for k in cdr.MODES['kong']}
    assert Counter(r['mode'] for r in data['sab23']) == {k: 60 for k in cdr.MODES['sab23']}
    data['pairing'] = pd.read_csv(PAIR_DATA, keep_default_na=False).to_dict('records')
    assert len(data['pairing']) == 500
    entries = read(TCR_DATA)
    for category, count in (('benchmark14', 14), ('held20', 20)):
        data['tcr-' + category] = [{'key': k, **v} for k, v in entries.items() if v['category'] == category]
        assert len(data['tcr-' + category]) == count
    data['chimera-imgt'], manifest = chimera_h3.load_dataset(scheme='imgt')
    assert len(data['chimera-imgt']) == 292
    _, _, _, scorer_sources = chimera_h3.official_modules()
    assert scorer_sources == manifest['official_source_sha256']
    for path in (PAIR_DATA, TCR_DATA, chimera_h3.DATA / 'imgt.jsonl', chimera_h3.DATA / 'imgt.manifest.json'):
        files[str(path)] = sha(path)
    return data, files


def input_cdr(model, rows):
    """Use authoritative integer positions; remove targets before collation."""
    import torch
    from dllm.pipelines.immune_llada.data.records import BioSeqRecord, BioSeqChain, CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import V12Collator
    records = []
    for row in rows:
        chains = []
        if 'antigen' in row:
            chains.append(BioSeqChain(row['antigen'], 'antigen'))
        for role, key in (('antibody_heavy', 'h'), ('antibody_light', 'l')):
            sequence = row['heavy' if key == 'h' else 'light']
            hidden = set(row['mask_' + key])
            if sequence:
                chains.append(BioSeqChain(''.join('A' if i in hidden else c for i, c in enumerate(sequence)), role))
        records.append(BioSeqRecord(chains, task_type='antibody_antigen' if 'antigen' in row else 'antibody', source='v12_generation_benchmark'))
    batch = V12Collator(model.config, hide_relation=True)(records)
    scope = torch.zeros_like(batch['attention_mask'])
    refs = []
    for i, row in enumerate(rows):
        reference = []
        for role, key in (('antibody_heavy', 'h'), ('antibody_light', 'l')):
            positions = ((batch['role_ids'][i] == CHAIN_ROLE_TO_ID[role]) & batch['residue_mask'][i]).nonzero().flatten()
            sequence = row['heavy' if key == 'h' else 'light']
            assert len(positions) == len(sequence), 'Truncated CDR condition'
            for index in row['mask_' + key]:
                scope[i, positions[index]] = True
                reference.append(row['gold_' + key][index])
        refs.append(''.join(reference))
    batch['input_ids'].masked_fill_(scope, model.tokenizer.mask_token_id)
    assert scope.any(1).all()
    return model.feature_args(batch), scope, refs


def input_pair(model, heavy, length, count):
    """Known light length and heavy only: no reference light residues accepted."""
    import torch
    from dllm.pipelines.immune_llada.data.records import BioSeqRecord, BioSeqChain, CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import V12Collator
    assert 0 < length < model.config.second_chain_capacity
    records = [BioSeqRecord([BioSeqChain(heavy, 'antibody_heavy'), BioSeqChain('A' * length, 'antibody_light')], task_type='antibody', source='v12_pairing_reference') for _ in range(count)]
    batch = V12Collator(model.config, hide_relation=True)(records)
    scope = batch['residue_mask'] & batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light'])
    slots = batch['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_light']) & batch['attention_mask']
    batch['input_ids'].masked_fill_(scope, model.tokenizer.mask_token_id)
    assert scope.sum(1).eq(length).all()
    assert batch['input_ids'][0, slots[0]][length] == model.tokenizer.eos_token_id
    return model.feature_args(batch), scope, slots


def input_tcr(model, entry, count):
    """No reference TCR/length; retain an all-MASK alpha canvas as context."""
    from dllm.pipelines.immune_llada.data.records import BioSeqRecord, BioSeqChain, CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import V12Collator
    records = [BioSeqRecord([BioSeqChain(entry['mhc_pseudo'], 'mhc'), BioSeqChain(entry['epitope'], 'peptide'), BioSeqChain('A', 'tcr_beta'), BioSeqChain('A', 'tcr_alpha')], task_type='tcr', source='v12_tcr_generation') for _ in range(count)]
    collator = V12Collator(model.config, hide_relation=True)
    collator.mode = 'generation'
    collator.target_roles = {'tcr_beta', 'tcr_alpha'}
    batch = collator(records)
    scope = batch['target_slot_mask'] & batch['role_ids'].eq(CHAIN_ROLE_TO_ID['tcr_beta'])
    alpha = batch['target_slot_mask'] & batch['role_ids'].eq(CHAIN_ROLE_TO_ID['tcr_alpha'])
    assert scope.sum(1).eq(model.config.first_chain_capacity).all()
    assert alpha.sum(1).eq(model.config.second_chain_capacity).all()
    assert batch['input_ids'][alpha].eq(model.tokenizer.mask_token_id).all()
    return model.feature_args(batch), scope


def chimera_row(row):
    return dict(row, mask_h=list(range(row['h3_start'], row['h3_end'])), mask_l=[], gold_h=row['heavy'], gold_l=row['light'])


@contextmanager
def argmax_proposals(enabled):
    """Independent greedy control: categorical argmax, same native CADD update.

    The frozen sampler has no greedy argument. This single-threaded evaluation
    context replaces ONLY torch.multinomial proposals, never model weights,
    continuous noise, scheduling, scoring, or any training source file.
    """
    import torch
    if not enabled:
        yield
        return
    original = torch.multinomial
    def greedy(probabilities, num_samples, **kwargs):
        assert num_samples == 1 and probabilities.ndim == 2
        return probabilities.argmax(-1, keepdim=True)
    torch.multinomial = greedy
    try:
        yield
    finally:
        torch.multinomial = original


def infer(model, features, scope, mode, seed, *, fp32=False, eos=False, greedy=False, steps=64):
    import torch
    from downstream.v12_diffusion_eval import SamplingControl
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample
    device = next(model.parameters()).device
    features = {k: v.to(device) for k, v in features.items()}
    scope = scope.to(device)
    precision = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' and not fp32 else nullcontext()
    with torch.inference_mode(), precision, argmax_proposals(greedy):
        result = sample(SamplingControl(model, enabled=mode == 'continuous_on'), features, scope, steps=steps, seed=seed, temperature=1., estimator='weighted', algorithm='entropy', allow_eos=eos)
    assert torch.equal(result['input_ids'][~scope], features['input_ids'][~scope])
    return result['input_ids'].cpu()


def parse(model, ids):
    tok = model.tokenizer
    eos = tok.eos_token_id in ids
    sequence_ids = ids[:ids.index(tok.eos_token_id)] if eos else ids
    valid = bool(sequence_ids) and all(t in tok.encode_residues('ACDEFGHIKLMNPQRSTVWY') for t in sequence_ids)
    return dict(sequence=''.join(tok.token(t) for t in sequence_ids) if valid else '', eos_found=eos, canonical=valid, raw_token_ids=ids)


def checks(run):
    import torch
    from downstream.v12_diffusion_eval import load
    data, _ = datasets()
    report = {}
    for device in ('cpu', 'cuda'):
        model, identity = load(SNAPSHOT, device)
        assert identity['model_sha256'] == EXPECTED_SHA
        checks_done = {}
        # All official inputs must fit before any benchmark predictions run.
        if device == 'cpu':
            for task in ('kong', 'sab23'):
                for left in range(0, len(data[task]), 32):
                    input_cdr(model, data[task][left:left+32])
            for row in data['pairing']:
                input_pair(model, row['h_sequence'].replace('-', ''), len(row['l_sequence'].replace('-', '')), 1)
            for task in ('tcr-benchmark14', 'tcr-held20'):
                for row in data[task]:
                    input_tcr(model, row, 1)
            for row in data['chimera-imgt']:
                assert not row['input_errors']
                input_cdr(model, [chimera_row(row)])
            checks_done['complete_input_coverage'] = {k: len(v) for k, v in data.items()}
        # Nine CDR target types, including noncontiguous SAb X masks.
        examples = []
        for task in ('kong', 'sab23'):
            examples += [next(r for r in data[task] if r['mode'] == c) for c in reader().MODES[task]]
        f, target, _ = input_cdr(model, examples)
        altered = [{**r, 'gold_h': 'G'*len(r['gold_h']), 'gold_l': 'G'*len(r['gold_l']), 'heavy': ''.join('W' if i in r['mask_h'] else c for i,c in enumerate(r['heavy'])), 'light': ''.join('W' if i in r['mask_l'] else c for i,c in enumerate(r['light']))} for r in examples]
        alt, alt_target, _ = input_cdr(model, altered)
        assert all(torch.equal(f[k], alt[k]) for k in f) and torch.equal(target, alt_target)
        budgets = 2 if device == 'cpu' else 64
        for mode in MODES:
            result = infer(model, f, target, mode, 42, steps=budgets)
            assert not result[target].eq(model.tokenizer.mask_token_id).any()
        checks_done['cdr_hidden_reference_and_fixed_conditions'] = True
        row = data['pairing'][0]
        f, target, slots = input_pair(model, row['h_sequence'].replace('-', ''), len(row['l_sequence'].replace('-', '')), 8 if device == 'cuda' else 1)
        out = infer(model, f, target, MODES[0], 42, eos=True, steps=budgets)
        assert torch.equal(out[~target], f['input_ids'][~target])
        checks_done['known_length_pairing_native_sample'] = True
        f, target = input_tcr(model, data['tcr-benchmark14'][0], 8 if device == 'cuda' else 1)
        alt, _ = input_tcr(model, {**data['tcr-benchmark14'][0], 'ref_binders': ['NOT_A_SEQUENCE']}, len(f['input_ids']))
        assert all(torch.equal(f[k], alt[k]) for k in f)
        out = infer(model, f, target, MODES[0], 42, eos=True, steps=budgets)
        greedy = infer(model, f, target, MODES[0], 142, eos=True, greedy=True, steps=budgets)
        assert torch.equal(greedy, infer(model, f, target, MODES[0], 142, eos=True, greedy=True, steps=budgets))
        checks_done['tcr_missing_alpha_context_hidden_reference_and_greedy_repeat'] = True
        row = chimera_row(data['chimera-imgt'][0])
        f, target, _ = input_cdr(model, [row])
        infer(model, f, target, MODES[0], 42, steps=budgets)
        checks_done['chimera_native_input_and_sample'] = True
        report[device] = checks_done
        del model
        torch.cuda.empty_cache()
        write(run / 'preflight.json', dict(status='checking', results=report, updated_utc=now()))
    # Actual numbering and scorer forwards, not just dependency imports.
    from abnumber import Chain
    from transformers import RoFormerTokenizer, RoFormerForSequenceClassification
    row = data['pairing'][0]
    assert Chain(row['h_sequence'].replace('-', ''), scheme='imgt').chain_type == 'H'
    assert Chain(row['l_sequence'].replace('-', ''), scheme='imgt').chain_type in ('K', 'L')
    for kind in ('kappa', 'lambda'):
        path = ROOT / 'data/downstream/immunomatch' / ('immunomatch-' + kind)
        tok = RoFormerTokenizer.from_pretrained(path, local_files_only=True)
        model = RoFormerForSequenceClassification.from_pretrained(path, local_files_only=True).eval()
        f = tok(' '.join(row['h_sequence'].replace('-', '')), ' '.join(row['l_sequence'].replace('-', '')), return_tensors='pt', truncation=True, max_length=256)
        with torch.no_grad():
            assert torch.isfinite(model(**f).logits).all()
    write(run / 'preflight.json', dict(status='passed', results=report, scorers='ANARCI H/L and both ImmunoMatch actual forward passed', model_sha256=EXPECTED_SHA, completed_utc=now()))


def prepare(run):
    from downstream.v12_diffusion_eval import audit_source
    assert read(run / 'preflight.json')['status'] == 'passed'
    assert not (run / 'plan.json').exists()
    data, files = datasets()
    sources = audit_source(SNAPSHOT)
    for path in [Path(__file__), CDR_READER, ROOT/'downstream/v12_diffusion_eval.py', ROOT/'downstream/v7_tcr_scoring.py', ROOT/'downstream/benchmark/tcr_generation_bench/scoring.py', ROOT/'downstream/benchmark/common/metrics.py', ROOT/'downstream/benchmark/ab_antigen/chimera_h3.py', ROOT/'scripts/downstream/debug_pairing_sampler.py', ROOT/'scripts/downstream/summarize_pairing_sampler_debug.py', *sorted((ROOT/'downstream/comp_chain/eval_scripts').glob('*.py'))]:
        sources[str(path)] = sha(path)
    for folder in (ROOT/'data/downstream/immunomatch', ROOT/'downstream/benchmark/data/tcr_generation_bench', ROOT/'downstream/benchmark/data/tcr_generation', ROOT/'downstream/benchmark/data/tcr_generation_fullref'):
        for path in sorted(folder.rglob('*')):
            if path.is_file() and (path.suffix in ('.json', '.csv', '.txt', '.safetensors', '.bin', '.tsv') or path.name == 'vocab.txt'):
                files[str(path)] = sha(path)
    shutil.copytree(SNAPSHOT, run/'checkpoint')
    assert sha(run/'checkpoint/model.safetensors') == EXPECTED_SHA
    plan = dict(frozen_utc=now(), checkpoint_sha256=EXPECTED_SHA, step=18000, tasks=list(TASKS), modes=list(MODES), source_sha256=sources, data_sha256=files, input_counts={k:len(v) for k,v in data.items()},
        decoder=dict(entrypoint='dllm.pipelines.immune_llada.fixed_chain.v12_diffusion.sample', steps=64, temperature=1., algorithm='entropy', estimator='weighted', vocabulary='20 standard amino acids; +EOS for pairing and TCR', control='same frozen weights and seeds; continuous state zeroed only in continuous_off', precision='bf16 except SAb23H2 fp32', greedy='TCR one extra categorical-argmax control; native continuous noise and schedule retained'),
        sampling_batches=dict(cdr=32, pairing=8, tcr=8, chimera=1, seeds='CDR 42+mode_index*100000+fold*10000+batch_start; pairing batch 42+8*heavy_index; TCR batch 42+candidate_start, greedy142; CHIMERA 42+sha256(complex_id)[:8]', warning='Batched CADD streams differ from older per-candidate seeds and decoder; on/off share this fixed protocol'),
        benchmark_contract=dict(kong='all 3127 records/CDR, inclusive position metadata, 10-fold macro AAR', sab23='all 60 IDs x 6 CDRs, all original design-FASTA X positions, original rounded sequence macro AAR', pairing='all 500 heavy x8 candidates; p0; reference length only; fixed visible EOS; original ImmunoMatch/ANARCI/diversity scorer; early EOS failures retained', tcr='benchmark14 main and held20 supplementary; 100 stochastic+1 argmax per target; no target reference/length; alpha all-MASK; native full-beta then original ANARCI/regex extraction and scoring', chimera='all 292 epitope_group test, IMGT H3, K1, original sequence AAR/CAAR scorer; no coordinates/contact masks in model input'),
        limitations=['Native CADD64 is not the old AirGen iter1/2 or pairing Gumbel iter16 decoder; no same-decoder ranking claim.', 'Held20 is supplementary validation-source data, not an independent test.', 'Pretraining exposure not re-audited for this checkpoint.', 'Sequence scores do not measure experimental binding.'])
    write(run/'plan.json', plan)
    write(run/'status.json', dict(status='prepared', updated_utc=now()))


def verify(run):
    plan = read(run/'plan.json')
    for group in ('source_sha256', 'data_sha256'):
        for path, expected in plan[group].items():
            assert sha(path) == expected, 'Changed frozen input: ' + path
    assert sha(run/'checkpoint/model.safetensors') == plan['checkpoint_sha256'] == EXPECTED_SHA
    return plan


def units(task, rows):
    """Stable atomic batches permit exact recovery without resampling finished work."""
    if task in ('kong', 'sab23'):
        for mi, mode in enumerate(reader().MODES[task]):
            for fold in range(10 if task == 'kong' else 1):
                subset = [r for r in rows if r['mode'] == mode and r['fold'] == fold]
                for left in range(0, len(subset), 32):
                    yield f'{mode}_{fold:02d}_{left:05d}', subset[left:left+32], 42+mi*100000+fold*10000+left
    else:
        for i, row in enumerate(rows):
            yield f'{i:05d}', [row], 42+8*i


def generate_unit(model, task, rows, mode, seed, index):
    if task in ('kong', 'sab23'):
        features, scope, refs = input_cdr(model, rows)
        ids = infer(model, features, scope, mode, seed, fp32=task=='sab23')
        output = []
        for j, (row, ref) in enumerate(zip(rows, refs)):
            seq = ''.join(model.tokenizer.token(t) for t in ids[j, scope[j]].tolist())
            assert len(seq) == len(ref)
            output.append(dict(mode=row['mode'], fold=row['fold'], row=row['row'], key=row['key'], mask_h=row['mask_h'], mask_l=row['mask_l'], reference=ref, sequence=seq, aar=sum(a==b for a,b in zip(ref,seq))/len(ref), batch_seed=seed, conditions_unchanged=True))
        return output
    row = rows[0]
    if task == 'pairing':
        heavy, ref = row['h_sequence'].replace('-', ''), row['l_sequence'].replace('-', '')
        features, scope, slots = input_pair(model, heavy, len(ref), 8)
        ids = infer(model, features, scope, mode, seed, eos=True)
        result = []
        for variant in range(8):
            raw = parse(model, ids[variant, slots[variant]].tolist())
            assert raw['raw_token_ids'][len(ref)] == model.tokenizer.eos_token_id
            assert all(t == model.tokenizer.mask_token_id for t in raw['raw_token_ids'][len(ref)+1:])
            result.append(dict(row_index=index, variant_idx=variant, h_sequence=heavy, raw_l_sequence=ref, gen_l_sequence=raw['sequence'], raw=raw, batch_seed=seed, conditions_unchanged=True))
        return result
    if task.startswith('tcr-'):
        from downstream.benchmark.tcr_generation_bench.scoring import extract_cdr3b_anarci, is_valid_cdr3b
        raw = []
        for left in range(0, 100, 8):
            features, scope = input_tcr(model, row, min(8,100-left))
            ids = infer(model, features, scope, mode, 42+left, eos=True)
            raw += [dict(parse(model, ids[j,scope[j]].tolist()), candidate_index=left+j, batch_seed=42+left) for j in range(len(ids))]
        features, scope = input_tcr(model, row, 1)
        ids = infer(model, features, scope, mode, 142, eos=True, greedy=True)
        raw.append(dict(parse(model, ids[0,scope[0]].tolist()), candidate_index=100, batch_seed=142, categorical_argmax=True))
        extracted = extract_cdr3b_anarci([r['sequence'] if r['eos_found'] else '' for r in raw])
        for item, cdr in zip(raw, extracted):
            item.update(full_sequence=item['sequence'], sequence=cdr if cdr and is_valid_cdr3b(cdr) else '', valid=bool(cdr and is_valid_cdr3b(cdr)))
        return [dict(pmhc=row['key'], sequences=[r['sequence'] for r in raw[:100]], greedy=raw[100]['sequence'], candidates=raw[:100], greedy_raw=raw[100], n_requested=100, n_valid=sum(r['valid'] for r in raw[:100]))]
    from downstream.benchmark.ab_antigen import chimera_h3
    attempt_seed = 42 + int(hashlib.sha256(row['complex_id'].encode()).hexdigest()[:8], 16)
    features, scope, refs = input_cdr(model, [chimera_row(row)])
    ids = infer(model, features, scope, mode, attempt_seed)
    sequence = ''.join(model.tokenizer.token(t) for t in ids[0,scope[0]].tolist())
    return [dict(complex_id=row['complex_id'], candidate=0, pred_sequence=sequence, status='ok', seed=attempt_seed, conditions_unchanged=True)]


def score_task(run, task, mode, rows):
    import numpy as np
    out = run/mode/task
    predictions = [json.loads(line) for line in (out/'predictions.jsonl').read_text().splitlines()]
    if task in ('kong', 'sab23'):
        result = dict(modes={})
        assert len(predictions) == len(rows)
        assert {(r['mode'],r['fold'],r['row']) for r in predictions} == {(r['mode'],r['fold'],r['row']) for r in rows}
        for cdr in reader().MODES[task]:
            subset = [r for r in predictions if r['mode']==cdr]
            values = [sum(a==b for a,b in zip(r['reference'],r['sequence']))/len(r['reference']) for r in subset]
            assert all(abs(v-r['aar'])<1e-12 for v,r in zip(values,subset))
            folds = [float(np.mean([v for v,r in zip(values,subset) if r['fold']==fold])*100) for fold in sorted({r['fold'] for r in subset})]
            result['modes'][cdr] = dict(airgen_aar_percent=float(np.mean(folds)) if task=='kong' else float(np.round(np.mean(values),4)*100), airgen_sd=float(np.std(folds)) if task=='kong' else float(np.round(np.std(values),4)*100), fold_means=folds, mean_sequence_aar_percent=float(np.mean(values)*100), n_sequences=len(values))
    elif task == 'pairing':
        import pandas as pd
        from scripts.downstream.debug_pairing_sampler import score
        from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
        assert len(predictions)==4000 and len({(r['row_index'],r['variant_idx']) for r in predictions})==4000
        frame = pd.DataFrame([{k:v for k,v in r.items() if k!='raw'} for r in predictions])
        frame.to_csv(out/'generated.csv', index=False)
        sys.path.insert(0,str(ROOT/'downstream/comp_chain/eval_scripts'))
        previous = Path.cwd()
        try:
            os.chdir(out)
            score(out)
        finally:
            os.chdir(previous)
        result = read(out/'metrics.json')
        assert result['total_pairs']==4000
        details = result['detailed_results']
        for key, field in [('gen_valid_rate','gen_valid'), ('overall_chain_match_rate','chain_match')]:
            assert abs(sum(bool(r[field]) for r in details)/4000-result[key])<1e-10
        diversity = sum(independent_diversity(g.gen_l_sequence.tolist()) for _,g in frame.groupby('h_sequence'))/frame.h_sequence.nunique()
        assert abs(diversity-result['diversity_mean'])<1e-10
    elif task.startswith('tcr-'):
        from downstream.v7_tcr_scoring import score_saved_candidates
        entries = {r['key']:{k:v for k,v in r.items() if k!='key'} for r in rows}
        assert [r['pmhc'] for r in predictions]==list(entries)
        assert all(len(r['candidates'])==100 and r['sequences']==[s['sequence'] for s in r['candidates']] for r in predictions)
        result = score_saved_candidates({r['pmhc']:r['sequences'] for r in predictions}, {r['pmhc']:r['greedy'] for r in predictions}, entries)
        result['generation_validity'] = dict(requested=len(rows)*100, valid=sum(r['n_valid'] for r in predictions), eos_found=sum(c['eos_found'] for r in predictions for c in r['candidates']))
    else:
        from downstream.benchmark.ab_antigen.chimera_h3 import score
        result = score(rows, predictions, candidates=1)
    result.update(checkpoint_sha256=EXPECTED_SHA, checkpoint_step=18000, continuous_mode=mode, native_sampler='v12_diffusion.sample/entropy/weighted/64', predictions_sha256=sha(out/'predictions.jsonl'), plan_sha256=sha(run/'plan.json'))
    write(out/'metrics.json', result)
    write(out/'verification.json', dict(status='passed', prediction_rows=len(predictions), predictions_sha256=sha(out/'predictions.jsonl'), metrics_sha256=sha(out/'metrics.json'), complete_original_coverage=True, updated_utc=now()))


def execute(run, only_score=False):
    import torch
    from downstream.v12_diffusion_eval import load
    plan = verify(run)
    data, _ = datasets()
    model = None
    if not only_score:
        model, identity = load(run/'checkpoint')
        write(run/'model_identity.json', identity)
    for task in TASKS:
        for mode in MODES:
            out = run/mode/task
            out.mkdir(parents=True, exist_ok=True)
            if (out/'verification.json').exists():
                done = read(out/'verification.json')
                assert done['status']=='passed' and sha(out/'predictions.jsonl')==done['predictions_sha256'] and sha(out/'metrics.json')==done['metrics_sha256']
                continue
            write(run/'status.json', dict(status='running', task=task, mode=mode, stage='scoring' if only_score else 'generation', updated_utc=now()))
            if not only_score:
                batches = list(units(task,data[task]))
                for i,(name,rows,seed) in enumerate(batches):
                    path = out/'batches'/(name+'.json')
                    if path.exists():
                        saved = read(path)
                        assert saved['plan_sha256']==sha(run/'plan.json') and saved['unit']==name
                        continue
                    started = time.monotonic()
                    values = generate_unit(model,task,rows,mode,seed,i)
                    write(path, dict(unit=name, plan_sha256=sha(run/'plan.json'), records=values, elapsed_seconds=time.monotonic()-started))
                    write(run/'status.json', dict(status='running', task=task, mode=mode, stage='generation', units_completed=i+1, units_total=len(batches), updated_utc=now()))
                    print(task, mode, i+1, '/',len(batches), flush=True)
                contents = ''.join(json.dumps(r,allow_nan=False)+'\n' for name,_,_ in batches for r in read(out/'batches'/(name+'.json'))['records'])
                path = out/'predictions.jsonl'
                if path.exists():
                    assert path.read_text()==contents
                else:
                    path.write_text(contents)
            write(run/'status.json', dict(status='running', task=task, mode=mode, stage='scoring', updated_utc=now()))
            score_task(run,task,mode,data[task])
            print('SCORED',task,mode,flush=True)
    verify(run)
    checksums = {str(p.relative_to(run)):sha(p) for p in sorted(run.glob('continuous_*/*/*')) if p.is_file() and p.name in ('metrics.json','predictions.jsonl','verification.json')}
    write(run/'COMPLETE.json',dict(status='success',finished_utc=now(),tasks=list(TASKS),modes=list(MODES),artifacts=checksums,plan_sha256=sha(run/'plan.json')))
    write(run/'status.json',dict(status='success',updated_utc=now()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--action',choices=('check','prepare','run','score'),required=True)
    args = parser.parse_args()
    run = args.run.resolve()
    run.mkdir(parents=True,exist_ok=True)
    import torch
    torch.set_num_threads(4)
    for kind in ('kappa','lambda'):
        os.environ['IMMUNOMATCH_'+kind.upper()+'_PATH']=str(ROOT/'data/downstream/immunomatch'/('immunomatch-'+kind))
    os.environ.setdefault('COMP_CHAIN_ANARCI_N_JOBS','4')
    try:
        if args.action=='check':
            checks(run)
        elif args.action=='prepare':
            prepare(run)
        else:
            execute(run,only_score=args.action=='score')
    except BaseException as error:
        write(run/'failure.json',dict(action=args.action,error=repr(error),traceback=traceback.format_exc(),at_utc=now()))
        raise


if __name__=='__main__':
    main()
