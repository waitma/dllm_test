"""Activate pllm/protenix_abtcr; run --action prepare/check/driver.

User-fixed57500, training-aligned relation, free EOS,32 steps, prefix0/3,
CFG0/1/1.5. Reuse verified CFG0 baselines exactly; generate the four guided
cells with the existing Guided adapter and unchanged free-EOS sampler/scorer.
"""
from collections import Counter, defaultdict
from contextlib import nullcontext
import csv
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
BASE=ROOT/'output/downstream_generation/cdr57500_pairing_relation_aligned_20261101'
SOURCE=ROOT/'scripts/downstream/explore_cdr57500_pairing_relation_aligned.py'
spec=importlib.util.spec_from_file_location('cfg32_corrected_shared',SOURCE)
aligned=importlib.util.module_from_spec(spec);spec.loader.exec_module(aligned)
core=aligned.core
core.RUN=ROOT/'output/downstream_generation/cdr57500_pairing_cfg32_free_eos_20261105'
core.__file__=str(Path(__file__).resolve())
old_score=core.score_cell
old_driver=core.driver


def prepare():
    core.RUN.mkdir(parents=True,exist_ok=True)
    assert not (core.RUN/'plan.json').exists(),'Use a new run; never overwrite frozen plans'
    p=json.loads((BASE/'plan.json').read_text())
    paths={Path(path) for path in p['sources']}
    paths.update([Path(__file__),SOURCE,ROOT/'scripts/downstream/run_cdr57500_pairing_cfg32.sh',
                  ROOT/'scripts/downstream/publish_cdr57500_pairing_cfg32.py'])
    p['sources']={str(path):core.sha(path) for path in sorted(paths)}
    p['matrix']=[dict(name=f's32_p{prefix}_cfg{cfg:g}',steps=32,prefix=prefix,cfg=cfg)
                 for cfg in (0.,1.,1.5) for prefix in (0,3)]
    p.update(cfg_formula='conditional + scale*(conditional - unconditional);0 disables the second forward',
        unconditional='mask observed heavy residue tokens and supplied light prefix; keep H EOS, native geometry, relation MASK and current generated light state',
        relation_input='MASK in both conditional and unconditional branches, as training corruption',
        guidance_vocab='calculate difference in float32 on allowed AA/EOS only; return original logits dtype; no inf-inf arithmetic',
        baseline_source=str(BASE),baseline_plan_sha256=core.sha(BASE/'plan.json'),
        selection='User requested CFG on same57500,32 steps; fixed CFG0/1/1.5 x prefix0/3 before generation. Test-set exploration, no test-based parameter selection.',
        total_candidates=6*500*8,reused_candidates=2*500*8,new_generated_candidates=4*500*8,
        comparison='Same frozen57500 and corrected-input free-EOS32 baseline; only CFG scale changes; no edit or tail repair')
    assert p['step']==57500 and p['total_candidates']==24000 and p['new_generated_candidates']==16000
    core.write(core.RUN/'plan.json',p);core.state(phase='prepared',cells_total=6)


def inputs(model,heavy,prefix):
    import torch
    from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
    f,target,pos=aligned.inputs(model,heavy,prefix)
    drop=f['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy']) & f['input_ids'].ne(model.tokenizer.mask_token_id) & f['input_ids'].ne(model.tokenizer.eos_token_id)
    assert f['input_ids'][drop].tolist()==model.tokenizer.encode_residues(heavy)
    drop[0,pos[:len(prefix)]]=True
    assert not (drop&target).any() and int(drop.sum())==len(heavy)+len(prefix)
    assert not f['input_ids'][target].eq(model.tokenizer.eos_token_id).any()
    return f,target,pos,drop


class CountedGuided(core.Guided):
    def __init__(self,model,drop,scale):
        super().__init__(model,drop,scale)
        self.forward_calls=0

    def denoise(self,**features):
        self.forward_calls+=1
        return super().denoise(**features)


def sample(model,f,target,pos,drop,cfg,seed):
    guided=CountedGuided(model,drop,cfg)
    raw=aligned.original.eos.decode(guided,f,target,pos,seed=seed,steps=32)
    assert guided.forward_calls==raw['steps']
    raw.update(cfg_scale=cfg,conditional_forward_calls=guided.forward_calls,
        unconditional_forward_calls=guided.forward_calls if cfg else 0,
        guidance='conditional + cfg*(conditional-unconditional)',relation_input='MASK')
    return raw


def check(p,device):
    import torch
    from downstream.diffusion_edit_eval import sequence_vocabulary
    core.state(phase='checking',device=device,cells_total=6)
    model,identity,frame=core.load(p,device)
    reports=[];branches=[]
    with sequence_vocabulary(model),torch.inference_mode():
        for row in frame.itertuples():
            h,l=row.h_sequence.replace('-',''),row.l_sequence.replace('-','')
            for prefix in (0,3):inputs(model,h,l[:prefix])
        row=frame.iloc[0];h,l=row.h_sequence.replace('-',''),row.l_sequence.replace('-','')
        for prefix in (0,3):
            f,t,pos,drop=inputs(model,h,l[:prefix])
            a=sample(model,f,t,pos,drop,0.,42)
            b=aligned.original.eos.decode(model,f,t,pos,seed=42,steps=32)
            assert a['raw_light_token_ids']==b['raw_light_token_ids']
            if device=='cuda':
                with (BASE/f's32_p{prefix}_cfg0/predictions.jsonl').open() as stream:historical=json.loads(next(stream))
                assert a['raw_light_token_ids']==historical['raw']['raw_light_token_ids']
            features={k:v.to(device).clone() for k,v in f.items()};d=drop.to(device)
            assert not (d&t.to(device)).any()
            # Exercise guidance after some target tokens already exist, using
            # synthetic letters rather than any withheld reference suffix.
            features['input_ids'][0,pos[prefix:prefix+2].to(device)]=torch.tensor(model.tokenizer.encode_residues('AG'),device=device)
            precision=torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' else nullcontext()
            observed=[];native=model.denoise
            def capture(**kwargs):
                observed.append({k:v.clone() for k,v in kwargs.items()})
                return native(**kwargs)
            model.denoise=capture
            try:
                with precision:guided,_=core.Guided(model,drop,1.).denoise(**features)
            finally:model.denoise=native
            assert len(observed)==2
            for key in features:
                if key!='input_ids':assert torch.equal(observed[0][key],observed[1][key])
            assert torch.equal(observed[0]['input_ids'],features['input_ids'])
            assert observed[1]['input_ids'][d].eq(model.tokenizer.mask_token_id).all()
            assert torch.equal(observed[0]['input_ids'][~d],observed[1]['input_ids'][~d])
            from dllm.pipelines.immune_llada.data.grammar import GRAMMAR_RELATION_TOKENS
            for token in GRAMMAR_RELATION_TOKENS:
                assert not observed[0]['input_ids'].eq(model.tokenizer.special_id(token)).any()
                assert not observed[1]['input_ids'].eq(model.tokenizer.special_id(token)).any()
            precision=torch.autocast('cuda',dtype=torch.bfloat16) if device=='cuda' else nullcontext()
            with precision:
                c,_=model.denoise(**observed[0]);u,_=model.denoise(**observed[1])
            allowed=model.allowed_target
            expected=(c[...,allowed].float()+(c[...,allowed].float()-u[...,allowed].float())).to(c.dtype)
            assert torch.equal(guided[...,allowed],expected) and torch.isfinite(guided[...,allowed]).all()
            branches.append(dict(prefix=prefix,conditional_unconditional_queries_checked=True,
                only_observed_residues_dropped=True,generated_state_and_geometry_identical=True,
                partially_generated_light_checked=True,relation_mask_in_both=True,guidance_formula_exact=True))
        for cell in p['matrix']:
            f,t,pos,drop=inputs(model,h,l[:cell['prefix']])
            a=sample(model,f,t,pos,drop,cell['cfg'],42)
            assert a['raw_light_token_ids'][:cell['prefix']]==model.tokenizer.encode_residues(l[:cell['prefix']])
            assert a==sample(model,f,t,pos,drop,cell['cfg'],42)
            reports.append(dict(**cell,status=a['status'],length=a.get('length'),
                conditional_calls=a['conditional_forward_calls'],unconditional_calls=a['unconditional_forward_calls']))
    core.write(core.RUN/f'{device}_checks.json',dict(status='passed',identity=identity,
        layouts_checked=1000,baseline_token_parity=True,historical_cuda_exact=device=='cuda',
        real_cfg_branches=branches,cells=reports,no_reference_length=True,no_forced_eos=True,deterministic=True))
    print('CHECK PASSED',device,flush=True)


def generate(p,cell):
    out=core.RUN/cell['name'];out.mkdir(exist_ok=True)
    if cell['cfg']==0:
        source=BASE/cell['name'];verification=json.loads((source/'verification.json').read_text())
        identity=json.loads((source/'identity.json').read_text())
        assert verification['status']=='passed' and verification['candidates']==4000
        assert verification['predictions_sha256']==core.sha(source/'predictions.jsonl')
        assert identity['model']['step']==57500 and identity['model']['model_sha256']==p['checkpoint_sha256']
        assert identity['cell']==cell and identity['plan_sha256']==p['baseline_plan_sha256']
        files=('predictions.jsonl','generated.csv','metrics.json','immunomatch_scores.json')
        for name in files:
            assert not (out/name).exists();shutil.copy2(source/name,out/name)
        core.write(out/'identity.json',dict(model=identity['model'],cell=cell,plan_sha256=core.sha(core.RUN/'plan.json')))
        core.write(out/'baseline_reuse.json',dict(status='verified_copy',source=str(source),
            files={name:core.sha(source/name) for name in files},verification_sha256=core.sha(source/'verification.json')))
        return
    from downstream.diffusion_edit_eval import sequence_vocabulary
    model,identity,frame=core.load(p,'cuda')
    core.write(out/'identity.json',dict(model=identity,cell=cell,plan_sha256=core.sha(core.RUN/'plan.json')))
    rows=[];statuses=Counter()
    with sequence_vocabulary(model),(out/'predictions.jsonl').open('x') as stream:
        for i,row in frame.iterrows():
            h,l=row.h_sequence.replace('-',''),row.l_sequence.replace('-','')
            f,t,pos,drop=inputs(model,h,l[:cell['prefix']])
            for variant in range(8):
                raw=sample(model,f,t,pos,drop,cell['cfg'],42+8*i+variant);statuses[raw['status']]+=1
                item=dict(row_index=int(i),variant_idx=variant,h_sequence=h,raw_l_sequence=l,
                    gen_l_sequence=raw.get('sequence') or '',raw=raw)
                stream.write(json.dumps(item)+'\n');rows.append({k:v for k,v in item.items() if k!='raw'})
            stream.flush();core.write(out/'progress.json',dict(heavy_completed=int(i)+1,candidates=len(rows),statuses=dict(statuses)))
            print(cell['name'],i+1,'/500',flush=True)
    with (out/'generated.csv').open('x') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    core.write(out/'generation_manifest.json',dict(status='complete',candidates=4000,statuses=dict(statuses),
        predictions_sha256=core.sha(out/'predictions.jsonl'),plan_sha256=core.sha(core.RUN/'plan.json')))


def score_cell(p,cell):
    if cell['cfg']!=0:old_score(p,cell)
    out=core.RUN/cell['name'];metrics=json.loads((out/'metrics.json').read_text())
    identity=json.loads((out/'identity.json').read_text())
    assert identity['model']['step']==57500 and identity['model']['model_sha256']==p['checkpoint_sha256']
    assert identity['cell']==cell and identity['plan_sha256']==core.sha(core.RUN/'plan.json')
    with (out/'generated.csv').open() as stream:frame=list(csv.DictReader(stream))
    with Path(p['data']).open() as stream:benchmark=list(csv.DictReader(stream))
    predictions=[json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    assert len(frame)==len(predictions)==metrics['total_pairs']==4000
    vocabulary=json.loads((Path(p['checkpoint'])/'vocabulary.json').read_text());lookup={s:i for i,s in enumerate(vocabulary)}
    groups=defaultdict(list)
    for i,(r,c) in enumerate(zip(predictions,frame)):
        h,l=benchmark[i//8]['h_sequence'].replace('-',''),benchmark[i//8]['l_sequence'].replace('-','')
        assert (r['row_index'],r['variant_idx'])==(i//8,i%8)
        assert (r['h_sequence'],r['raw_l_sequence'],r['gen_l_sequence'])==(h,l,c['gen_l_sequence'])
        assert (c['h_sequence'],c['raw_l_sequence'])==(h,l)
        raw=r['raw'];tokens=raw['raw_light_token_ids'];assert len(tokens)==135 and lookup['<mask>'] not in tokens
        assert raw['conditions_unchanged'] and raw['cfg_scale']==cell['cfg'] and raw['length_condition']=='none'
        assert tokens[:cell['prefix']]==[lookup[a] for a in l[:cell['prefix']]]
        expected=''.join(vocabulary[t] for t in tokens[:tokens.index(lookup['<eos>'])]) if lookup['<eos>'] in tokens and tokens.index(lookup['<eos>'])>0 else ''
        assert r['gen_l_sequence']==expected
        if cell['cfg']:
            assert raw['conditional_forward_calls']==raw['unconditional_forward_calls']==raw['steps']
            assert raw['relation_input']=='MASK'
        groups[h].append(r['gen_l_sequence'])
    if cell['cfg']==0:
        receipt=json.loads((out/'baseline_reuse.json').read_text())
        for name,digest in receipt['files'].items():assert core.sha(out/name)==core.sha(Path(receipt['source'])/name)==digest
    scores=json.loads((out/'immunomatch_scores.json').read_text())['gen_l_sequence'];details=metrics['detailed_results']
    assert len(scores)==len(details)==4000 and all(0<=v<=1 for v in scores)
    assert abs(sum(scores)/4000-metrics['gen_immunomatch_mean'])<1e-10
    for name,field in [('gen_valid_rate','gen_valid'),('overall_chain_match_rate','chain_match')]:
        assert abs(sum(bool(d[field]) for d in details)/4000-metrics[name])<1e-10
    from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
    assert abs(sum(independent_diversity(g) for g in groups.values())/len(groups)-metrics['diversity_mean'])<1e-10
    assert [d['gen_length'] for d in details]==[len(r['gen_l_sequence']) for r in predictions]
    core.write(out/'verification.json',dict(status='passed',cell=cell,candidates=4000,
        predictions_sha256=core.sha(out/'predictions.jsonl'),metrics_sha256=core.sha(out/'metrics.json'),
        scores_sha256=core.sha(out/'immunomatch_scores.json'),plan_sha256=core.sha(core.RUN/'plan.json'),
        baseline_reuse=cell['cfg']==0,checks='Source-bound57500 identity, all500x8 members, EOS/prefix, actual guided calls, saved scores and independent diversity.'))


def driver(p):
    old_driver(p)
    try:
        core.state(phase='publishing',cells_completed=6)
        subprocess.run([sys.executable,'-B',str(ROOT/'scripts/downstream/publish_cdr57500_pairing_cfg32.py')],check=True)
        core.state(phase='complete',cells_completed=6,candidates=24000,new_generated_candidates=16000)
    except Exception as exc:
        core.state(phase='publication_failed',error=repr(exc));raise


core.prepare,core.check,core.generate,core.score_cell,core.driver=prepare,check,generate,score_cell,driver

if __name__=='__main__':core.main()
