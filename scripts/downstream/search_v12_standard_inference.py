"""Activate pllm/protenix_abtcr; run THIS_FILE prepare|pairing-screen|pairing-full.

Conventional inference search on immutable checkpoints. Uses native CADD
sample, varying steps, temperature and ordinary classifier-free guidance.
No training, reranking, editing, repair, or alternate sampling algorithm.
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

RUN = ROOT/'output/downstream_generation/v12_standard_inference_search_20261119'
BASE = ROOT/'output/downstream_generation/v12_diffusion18000_generation_benchmark_20261119'
PANEL = [round(i*499/31) for i in range(32)]
SETTINGS = [(64,1.,0.), (32,.1,0.), (64,.1,0.), (64,.1,1.), (64,.1,1.5),
            (32,.7,1.5), (64,.7,1.5), (64,.3,1.5), (128,.1,1.5)]
CONFIGS = {f'ck{ck}_s{s}_t{t:g}_cfg{g:g}':dict(checkpoint=ck, steps=s, temperature=t, cfg=g)
           for ck in (10000,18000,24000) for s,t,g in SETTINGS}


class GuidedNative:
    """Conventional CFG only; same latent, masks and native diffusion update."""
    def __init__(self, model, drop, scale):
        self.model, self.drop, self.scale = model, drop, scale

    def __getattr__(self, name):
        return getattr(self.model, name)

    def denoise_continuous(self, features, state, mask):
        conditional = self.model.denoise_continuous(features, state, mask)
        if not self.scale:
            return conditional
        ids = features['input_ids'].clone()
        ids[self.drop.to(ids.device)] = self.tokenizer.mask_token_id
        unconditional = self.model.denoise_continuous({**features,'input_ids':ids}, state, mask)
        allowed = self.allowed_target
        output = conditional.clone()
        c, u = conditional[...,allowed].float(), unconditional[...,allowed].float()
        output[...,allowed] = (c+self.scale*(c-u)).to(conditional.dtype)
        return output


def verify():
    p = b.read(RUN/'plan.json')
    assert p['configs'] == CONFIGS and p['panel'] == PANEL
    for path, digest in p['sources'].items():
        assert b.sha(path) == digest, path
    assert b.sha(b.PAIR_DATA) == p['pairing_data_sha256']
    assert b.sha(RUN/'snapshots.json') == p['snapshots_sha256']
    return p


def prepare():
    b.verify(BASE)
    snapshots = b.read(RUN/'snapshots.json')
    for snap in snapshots.values():
        for name, digest in snap['files'].items():
            assert b.sha(Path(snap['snapshot'])/name) == digest
    sources = b.read(BASE/'plan.json')['source_sha256'].copy()
    sources[str(Path(__file__))] = b.sha(Path(__file__))
    p = dict(configs=CONFIGS, panel=PANEL, sources=sources, snapshots_sha256=b.sha(RUN/'snapshots.json'),
             pairing_data_sha256=b.sha(b.PAIR_DATA),
             full_scope=['kong','sab23','pairing','tcr-benchmark14','tcr-held20','chimera-imgt'],
             stages={'pairing':'screen27 settings on32 heavies, then top3 full500x8',
                     'cdr':'checkpoint/steps/temperature/argmax search then full original Kong and SAb protocols',
                     'tcr-benchmark14':'checkpoint/steps/temperature comparison with original100+1 candidate protocol',
                     'tcr-held20':'supplementary evaluation with same selected TCR configuration',
                     'chimera-imgt':'checkpoint/steps/temperature/argmax comparison on original K1 protocol'},
             pairing_protocol='native CADD entropy/weighted; continuous on; p0/reference length; original20 AA+EOS; all failed candidates retained',
             cfg='conditional + scale*(conditional-unconditional); drop observed H residues only; keep H EOS, relation MASK, layout, generated L and shared continuous latent',
             selection='Top3 screen ImmunoMatch, descending diversity then name for ties; full-set results decide best tested. All validity/diversity/type metrics retained.',
             limits='Exploration on known benchmark; best tested configurations, not a global optimality or independent generalization claim. Historical57500 weights unavailable.')
    if (RUN/'plan.json').exists():
        assert b.read(RUN/'plan.json') == p
    else:
        b.write(RUN/'plan.json', p)
    if not (RUN/'goal_progress.json').exists():
        b.write(RUN/'goal_progress.json',dict(status='active',pairing='prepared',kong='pending',sab23='pending',
                tcr_benchmark14='pending',tcr_held20='pending',chimera_imgt='pending',updated_utc=b.now()))


def generate(model, row, index, config):
    import torch
    from dllm.pipelines.immune_llada.fixed_chain.v12_diffusion import sample
    from dllm.pipelines.immune_llada.data.records import CHAIN_ROLE_TO_ID
    heavy, ref = row['h_sequence'].replace('-',''), row['l_sequence'].replace('-','')
    f, target, slots = b.input_pair(model, heavy, len(ref), 8)
    drop = f['role_ids'].eq(CHAIN_ROLE_TO_ID['antibody_heavy']) & f['position_ids'].ge(1) & f['position_ids'].le(len(heavy))
    assert not (drop & target).any()
    device = next(model.parameters()).device
    f = {k:v.to(device) for k,v in f.items()}
    scope = target.to(device)
    with torch.inference_mode(), torch.autocast('cuda',dtype=torch.bfloat16):
        result = sample(GuidedNative(model,drop,config['cfg']),f,scope,steps=config['steps'],seed=42+8*index,
                        temperature=config['temperature'],estimator='weighted',algorithm='entropy',allow_eos=True)
    assert torch.equal(result['input_ids'][~scope],f['input_ids'][~scope])
    ids = result['input_ids'].cpu()
    values = []
    for variant in range(8):
        raw = b.parse(model,ids[variant,slots[variant]].tolist())
        assert raw['raw_token_ids'][len(ref)] == model.tokenizer.eos_token_id
        assert all(x == model.tokenizer.mask_token_id for x in raw['raw_token_ids'][len(ref)+1:])
        values.append(dict(row_index=index,variant_idx=variant,h_sequence=heavy,raw_l_sequence=ref,
                           gen_l_sequence=raw['sequence'],raw=raw,batch_seed=42+8*index,conditions_unchanged=True))
    return values


def check():
    import pandas as pd
    import torch
    from downstream.v12_diffusion_eval import load
    from scripts.downstream.run_v12_pairing_lowtemp import generate as original_generate
    verify()
    data=pd.read_csv(b.PAIR_DATA,keep_default_na=False).to_dict('records')
    model,identity=load(RUN/'checkpoints/18000')
    old=[json.loads(s) for s in (BASE/'continuous_on/pairing/predictions.jsonl').read_text().splitlines()][:8]
    assert generate(model,data[0],0,CONFIGS['ck18000_s64_t1_cfg0'])==old
    assert generate(model,data[0],0,CONFIGS['ck18000_s64_t0.1_cfg0'])==original_generate(model,data[0],0,dict(estimator='weighted',temperature=.1,continuous=True))
    assert len(generate(model,data[0],0,CONFIGS['ck18000_s64_t0.1_cfg1.5']))==8
    # Independent arithmetic and conditional-drop check with a tiny instrumented model.
    class Probe:
        allowed_target=torch.tensor([True,True,False])
        tokenizer=type('Tokenizer',(),dict(mask_token_id=9))()
        def denoise_continuous(self,features,state,mask):
            calls.append((features['input_ids'].clone(),state,mask))
            return torch.tensor([[[2.,3.,float('-inf')]]]) if len(calls)==1 else torch.tensor([[[1.,1.,float('-inf')]]])
    calls=[];state=object();mask=object();ids=torch.tensor([[1,2,3]])
    result=GuidedNative(Probe(),torch.tensor([[True,False,False]]),1.5).denoise_continuous({'input_ids':ids},state,mask)
    assert torch.equal(calls[0][0],ids) and calls[1][0].tolist()==[[9,2,3]]
    assert all(s is state and m is mask for _,s,m in calls)
    assert result[0,0,:2].tolist()==[3.5,6.] and not torch.isnan(result).any()
    b.write(RUN/'preflight.json',dict(status='passed',identity=identity,baseline_exact_replay=8,low_temperature_adapter_equivalence=8,guidance_cuda_candidates=8,cfg_arithmetic_and_shared_latent=True,plan_sha256=b.sha(RUN/'plan.json'),updated_utc=b.now()))


def score(out, data, indices, config):
    import numpy as np
    import pandas as pd
    from scripts.downstream.debug_pairing_sampler import score as original_score
    from scripts.downstream.summarize_pairing_sampler_debug import independent_diversity
    sys.path.insert(0,str(ROOT/'downstream/comp_chain/eval_scripts'))
    values = [json.loads(s) for s in (out/'predictions.jsonl').read_text().splitlines()]
    assert [(v['row_index'],v['variant_idx']) for v in values] == [(i,j) for i in indices for j in range(8)]
    for v in values:
        row = data[v['row_index']]
        assert v['h_sequence'] == row['h_sequence'].replace('-','')
        assert v['raw_l_sequence'] == row['l_sequence'].replace('-','')
    pd.DataFrame([{k:v for k,v in row.items() if k!='raw'} for row in values]).to_csv(out/'generated.csv',index=False)
    cwd = Path.cwd()
    try:
        os.chdir(out)
        original_score(out)
    finally:
        os.chdir(cwd)
    m = b.read(out/'metrics.json')
    scores = b.read(out/'immunomatch_scores.json')['gen_l_sequence']
    assert m['total_pairs'] == len(values) == len(scores) == 8*len(indices)
    assert abs(np.mean(scores)-m['gen_immunomatch_mean']) < 1e-10
    for key, field in [('gen_valid_rate','gen_valid'),('overall_chain_match_rate','chain_match')]:
        assert abs(np.mean([bool(d[field]) for d in m['detailed_results']])-m[key]) < 1e-10
    div = np.mean([independent_diversity([v['gen_l_sequence'] for v in values if v['row_index']==i]) for i in indices])
    assert abs(div-m['diversity_mean']) < 1e-10
    m.update(configuration=config,checkpoint_sha256=b.read(RUN/'snapshots.json')[str(config['checkpoint'])]['files']['model.safetensors'],
             task='pairing',scope='full500' if len(indices)==500 else 'screen32',plan_sha256=b.sha(RUN/'plan.json'))
    b.write(out/'metrics.json',m)
    b.write(out/'VERIFIED.json',dict(status='passed',candidates=len(values),indices=indices,
            artifacts={str(out/f):b.sha(out/f) for f in ('metrics.json','predictions.jsonl','immunomatch_scores.json')},updated_utc=b.now()))


def execute(stage):
    import torch
    import pandas as pd
    from downstream.v12_diffusion_eval import load
    verify()
    assert b.read(RUN/'preflight.json')['plan_sha256']==b.sha(RUN/'plan.json')
    data = pd.read_csv(b.PAIR_DATA,keep_default_na=False).to_dict('records')
    assert len(data)==500
    if stage=='pairing-screen':
        configs, indices = CONFIGS, PANEL
    else:
        selection = b.read(RUN/'pairing_selection.json')
        assert b.sha(RUN/'pairing_screen_summary.json') == selection['screen_summary_sha256']
        configs = {name:CONFIGS[name] for name in selection['names']}
        indices = list(range(500))
    model, current = None, None
    completed = {}
    for name, config in configs.items():
        out = RUN/stage/name
        out.mkdir(parents=True,exist_ok=True)
        if (out/'VERIFIED.json').exists():
            proof = b.read(out/'VERIFIED.json')
            assert proof['status']=='passed' and proof['indices']==indices
            for path,digest in proof['artifacts'].items():assert b.sha(path)==digest
            completed[name] = b.read(out/'metrics.json')
            continue
        if current != config['checkpoint']:
            if model is not None:del model
            torch.cuda.empty_cache()
            model,identity = load(RUN/'checkpoints'/str(config['checkpoint']))
            current = config['checkpoint']
            b.write(RUN/f'identity_{current}.json',identity)
        values = []
        for count,index in enumerate(indices):
            path = out/'batches'/f'{index:05d}.json'
            if path.exists():
                saved = b.read(path)
                assert saved['plan_sha256']==b.sha(RUN/'plan.json')
                batch = saved['records']
            else:
                batch = generate(model,data[index],index,config)
                b.write(path,dict(records=batch,plan_sha256=b.sha(RUN/'plan.json')))
            values.extend(batch)
            b.write(RUN/'status.json',dict(status='running',stage=stage,config=name,heavies_completed=count+1,
                    heavies_total=len(indices),configs_completed=len(completed),configs_total=len(configs),updated_utc=b.now()))
            if (count+1)%8==0:print(stage,name,count+1,'/',len(indices),flush=True)
        (out/'predictions.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in values))
        if name=='ck18000_s64_t1_cfg0':
            old=[json.loads(s) for s in (BASE/'continuous_on/pairing/predictions.jsonl').read_text().splitlines()]
            assert values==[v for v in old if v['row_index'] in indices]
            b.write(out/'native_replay.json',dict(exact_candidates=len(values)))
        b.write(RUN/'status.json',dict(status='running',stage=stage,config=name,phase='scoring',updated_utc=b.now()))
        score(out,data,indices,config)
        completed[name]=b.read(out/'metrics.json')
        summary={n:{k:m[k] for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean','configuration')} for n,m in completed.items()}
        b.write(RUN/(stage+'_partial_summary.json'),summary)
    summary={n:{k:m[k] for k in ('gen_immunomatch_mean','gen_valid_rate','overall_chain_match_rate','diversity_mean','configuration')} for n,m in completed.items()}
    verify()
    b.write(RUN/(stage.replace('-','_')+'_summary.json'),summary)
    if stage=='pairing-screen':
        names=sorted(summary,key=lambda n:(-summary[n]['gen_immunomatch_mean'],-summary[n]['diversity_mean'],n))[:3]
        b.write(RUN/'pairing_selection.json',dict(names=names,screen_summary_sha256=b.sha(RUN/'pairing_screen_summary.json'),updated_utc=b.now()))
    b.write(RUN/(stage+'_COMPLETE.json'),dict(status='passed',configs=list(configs),updated_utc=b.now()))
    progress=b.read(RUN/'goal_progress.json');progress.update(pairing=stage+' complete',updated_utc=b.now());b.write(RUN/'goal_progress.json',progress)
    b.write(RUN/'status.json',dict(status=stage+' complete',updated_utc=b.now()))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','check','pairing-screen','pairing-full'))
    args=parser.parse_args()
    for kind in ('kappa','lambda'):
        os.environ['IMMUNOMATCH_'+kind.upper()+'_PATH']=str(ROOT/'data/downstream/immunomatch'/('immunomatch-'+kind))
    try:
        prepare() if args.action=='prepare' else check() if args.action=='check' else execute(args.action)
    except BaseException:
        b.write(RUN/'failure.json',dict(action=args.action,traceback=traceback.format_exc(),updated_utc=b.now()))
        raise
