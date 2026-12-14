"""Activate pllm/protenix_abtcr; run --action prepare/check/driver.

Free-EOS pairing: no reference length argument, fixed native capacity only.
Reuse the previous driver, checkpoint binding and scoring without changing them.
"""
import csv
import importlib.util
import json
from collections import Counter
from contextlib import nullcontext
from pathlib import Path

ROOT = Path('/project_c20250601/251105016/project/dllm_test')
SOURCE = ROOT / 'scripts/downstream/explore_diffusion_pairing.py'
spec = importlib.util.spec_from_file_location('pairing_eos_core', SOURCE)
core = importlib.util.module_from_spec(spec)
spec.loader.exec_module(core)
core.RUN = ROOT / 'output/downstream_generation/diffusion_edit_v7_76500_pairing_free_eos_20261028'
core.__file__ = str(Path(__file__).resolve())
old_prepare, old_score = core.prepare, core.score_cell


def prepare():
    old_prepare()
    path = core.RUN / 'plan.json'
    p = json.loads(path.read_text())
    p['matrix'] = [dict(name=f's{s}_p{n}_cfg0', steps=s, prefix=n, cfg=0.)
                   for s in (16, 32, 64, 96, 128) for n in (0, 3)]
    for source in (SOURCE, ROOT / 'scripts/downstream/run_diffusion_pairing_eos.sh'):
        p['sources'][str(source)] = core.sha(source)
    p.update(length_condition='none; native capacity 135 tokens including generated EOS',
             eos='not supplied or forced; parse first generated EOS after filling canvas',
             failed_generation='no EOS or empty chain: empty scored output, keep raw tokens and attempt',
             reference_usage='only prefix[:3] when enabled; full reference saved for scoring only',
             cfg_formula='disabled; conditional forward only')
    core.write(path, p)


def inputs(model, heavy, prefix):
    import torch
    from dllm.pipelines.immune_llada.data.records import BioSeqChain, CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.v3.layout import GenerationRequest
    from dllm.pipelines.immune_llada.fixed_chain.layout import FixedChainCollator
    assert len(prefix) in (0, 3)
    req = GenerationRequest((BioSeqChain(heavy, 'antibody_heavy'),), (('antibody_light', 'full'),))
    features = model.feature_args(FixedChainCollator(model.config, mode='generation')([req]))
    pos = ((features['role_ids'][0] == CHAIN_ROLE_TO_ID['antibody_light'])
           & features['attention_mask'][0]).nonzero().flatten()
    assert len(pos) == model.config.second_chain_capacity == 135
    assert features['input_ids'][0, pos].eq(model.tokenizer.mask_token_id).all()
    features['input_ids'][0, pos[:len(prefix)]] = torch.tensor(model.tokenizer.encode_residues(prefix), dtype=torch.long)
    target = torch.zeros_like(features['attention_mask'])
    target[0, pos[len(prefix):]] = True
    assert not features['input_ids'][0, pos].eq(model.tokenizer.eos_token_id).any()
    assert int(target.sum()) == 135-len(prefix)
    return features, target, pos


def decode(model, features, target, positions, *, seed, steps):
    import torch
    from dllm.pipelines.immune_llada.fixed_chain.generation import parse_chain
    from dllm.pipelines.qwen3_vl_arch.sampling_bioseq import _sample_tokens, _confidence_decoding
    device = next(model.parameters()).device
    native = {k:v.to(device).clone() for k,v in features.items()}
    target, positions = target.to(device), positions.to(device)
    ids, pending = native['input_ids'].clone(), target.clone()
    assert ids[target].eq(model.tokenizer.mask_token_id).all()
    devices = [] if device.type == 'cpu' else [device.index if device.index is not None else torch.cuda.current_device()]
    precision = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
    with torch.random.fork_rng(devices=devices), torch.inference_mode(), precision:
        torch.random.default_generator.manual_seed(seed)
        for index in devices:
            torch.cuda.default_generators[index].manual_seed(seed)
        for step in range(1, steps+1):
            logits, _ = model.denoise(**{**native, 'input_ids':ids})
            before = pending.clone()
            proposal, confidence = _sample_tokens(logits, 'gumbel_argmax', 1.)
            pending, ids, _ = _confidence_decoding(
                ids, torch.zeros_like(ids, dtype=torch.float32), proposal, confidence,
                'confidence-deterministic-linear', pending, target, step, steps)
            assert model.allowed_target[ids[before & ~pending]].all()
            assert torch.equal(ids[~target], native['input_ids'][~target])
            if not pending.any():
                break
    assert not pending.any()
    raw = ids[0, positions].tolist()
    return dict(**parse_chain(model.tokenizer, raw), raw_light_token_ids=raw,
                steps=step, capacity=len(raw), eos_present=model.tokenizer.eos_token_id in raw,
                conditions_unchanged=True, length_condition='none', cfg_scale=0.)


def check(p, device):
    import torch
    from downstream.diffusion_edit_eval import sequence_vocabulary
    from downstream.fixed_chain_pairing import decode as reference_decode
    # Bind the frozen research package before importing model modules.
    model, identity, frame = core.load(p, device)
    from scripts.downstream.run_fixed_chain_pairing_reference import reference_input
    reports = []
    with sequence_vocabulary(model):
        for row in frame.itertuples():
            h,l = row.h_sequence.replace('-', ''),row.l_sequence.replace('-', '')
            for n in (0,3):
                a,t,pos = inputs(model,h,l[:n])
                b,u,_ = inputs(model,h,(l[:n]+'G'*200)[:n])
                assert all(torch.equal(v,b[k]) for k,v in a.items()) and torch.equal(t,u)
        row = frame.iloc[0];h,l = row.h_sequence.replace('-', ''),row.l_sequence.replace('-', '')
        f,t,pos = reference_input(model,h,len(l))
        a = decode(model,f,t,pos,seed=42,steps=16)
        b = reference_decode(model,f,t,pos,seed=42,steps=16)
        assert a['raw_light_token_ids'] == b['raw_light_token_ids']
        if device == 'cuda':
            with (core.BASE/'pairing/predictions.jsonl').open() as stream:old=json.loads(next(stream))
            assert a['raw_light_token_ids'] == old['raw']['raw_light_token_ids']
        for cell in p['matrix']:
            f,t,pos=inputs(model,h,l[:cell['prefix']])
            a=decode(model,f,t,pos,seed=42,steps=cell['steps'])
            assert a['raw_light_token_ids'][:cell['prefix']] == model.tokenizer.encode_residues(l[:cell['prefix']])
            reports.append(dict(**cell,status=a['status'],length=a.get('length')))
        assert a == decode(model,f,t,pos,seed=42,steps=cell['steps'])
        from dllm.pipelines.immune_llada.fixed_chain.generation import parse_chain
        assert parse_chain(model.tokenizer,model.tokenizer.encode_residues('A'*135))['status']=='capacity_exhausted'
        assert parse_chain(model.tokenizer,[model.tokenizer.eos_token_id])['status']=='empty_chain'
    core.write(core.RUN/f'{device}_checks.json',dict(status='passed',identity=identity,
               layouts_checked=1000,reference_suffix_and_length_not_inputs=True,
               sampler_parity=True,deterministic=True,cells=reports))
    print('CHECK PASSED',device,flush=True)


def generate(p, cell):
    from downstream.diffusion_edit_eval import sequence_vocabulary
    assert cell['cfg']==0
    model,identity,frame=core.load(p,'cuda')
    out=core.RUN/cell['name'];out.mkdir(exist_ok=True)
    core.write(out/'identity.json',dict(model=identity,cell=cell,plan_sha256=core.sha(core.RUN/'plan.json')))
    rows=[];statuses=Counter();lengths=[]
    with sequence_vocabulary(model), (out/'predictions.jsonl').open('x') as stream:
        for i,row in frame.iterrows():
            h,l=row.h_sequence.replace('-',''),row.l_sequence.replace('-','')
            f,t,pos=inputs(model,h,l[:cell['prefix']])
            for v in range(8):
                raw=decode(model,f,t,pos,seed=42+8*i+v,steps=cell['steps'])
                statuses[raw['status']]+=1
                if raw['status']=='ok':lengths.append(raw['length'])
                item=dict(row_index=int(i),variant_idx=v,h_sequence=h,raw_l_sequence=l,
                          gen_l_sequence=raw.get('sequence') or '',raw=raw)
                stream.write(json.dumps(item)+'\n')
                rows.append({k:value for k,value in item.items() if k!='raw'})
            stream.flush()
            core.write(out/'progress.json',dict(heavy_completed=int(i)+1,candidates=len(rows),statuses=dict(statuses)))
            print(cell['name'],i+1,'/500',flush=True)
    with (out/'generated.csv').open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    core.write(out/'generation_diagnostics.json',dict(candidates=len(rows),statuses=dict(statuses),
               generated_lengths=lengths,mean_length=sum(lengths)/len(lengths) if lengths else None,
               no_reference_length=True,no_forced_eos=True))


core.prepare,core.check,core.generate=prepare,check,generate

if __name__=='__main__':
    core.main()
