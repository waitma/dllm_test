"""Activate pllm/protenix_abtcr; --action prepare/check/driver.

Evaluate completed OAS-only step300000 with the existing free-EOS sampler.
Preparation makes a byte-verified inference snapshot with current source paths.
"""
import importlib.util
import json
import shutil
from contextlib import contextmanager
from pathlib import Path

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
EOS_SOURCE=ROOT/'scripts/downstream/explore_diffusion_pairing_eos.py'
spec=importlib.util.spec_from_file_location('oas_eos_shared',EOS_SOURCE)
eos=importlib.util.module_from_spec(spec);spec.loader.exec_module(eos)
core=eos.core
core.RUN=ROOT/'output/downstream_generation/oas_only_75m_step300000_pairing_free_eos_20261028'
core.BASE=core.RUN
core.__file__=str(Path(__file__).resolve())
ORIGINAL=ROOT/'output/immune_v5_fixed_chain_75m_oas_300k_b512_20261015/checkpoint-300000'


def snapshot():
    receipt=json.loads((ORIGINAL/'formal_checkpoint.json').read_text())
    binding=json.loads((ORIGINAL/'run_provenance.json').read_text())
    import hashlib
    digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()
    assert receipt['step']==300000 and receipt['rank_acknowledgments']==list(range(8))
    assert len({r['sha256'] for r in receipt['rank_parameter_digests']})==1
    assert receipt['binding_sha256']==digest(binding)
    assert binding['data_selection']['train_sources']==binding['data_selection']['validation_sources']==['oas']
    assert binding['initialization']=='random_from_scratch'
    out=core.RUN/'checkpoint';out.mkdir(parents=True,exist_ok=False)
    names=['model.safetensors','research_config.json','immune_config.json','vocabulary.json','trainer_state.json']
    for name in names+['run_provenance.json']:
        assert core.sha(ORIGINAL/name)==receipt['files'][name],name
    for name in names:shutil.copy2(ORIGINAL/name,out/name)
    archive=core.RUN/'original_checkpoint_metadata';archive.mkdir()
    for name in ['run_provenance.json','formal_checkpoint.json']:
        shutil.copy2(ORIGINAL/name,archive/name)
    staged=json.loads((ROOT/'output/oas_resume11000_r5_20261024/staged_view.json').read_text())['directory_mapping']
    oldroot='/vepfs-mlp2/c20250601/251105016/project/dllm_test'
    source=core.RUN/'source';dependencies=core.RUN/'bound_dependencies';copied={}
    for old,expected in binding['source_files'].items():
        candidates=[ROOT/Path(old).relative_to(oldroot)]
        for prefix,folder in staged.items():
            if Path(old).is_relative_to(prefix):candidates.append(Path(folder)/Path(old).relative_to(prefix))
        actual=next((p for p in candidates if p.is_file() and core.sha(p)==expected),None)
        assert actual is not None,'Original source bytes unavailable: '+old
        if Path(old).is_relative_to(binding['source_root']):
            target=source/Path(old).relative_to(binding['source_root'])
        else:target=dependencies/Path(old).relative_to(oldroot)
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(actual,target)
        assert core.sha(target)==expected
        copied[str(target)]=expected
    # This is an inference binding, not a rewritten claim about training paths.
    new=dict(schema='immune.fixed_chain.inference_snapshot.v1',variant=binding['variant'],
             config=binding['config'],options=binding['options'],source_root=str(source),source_files=copied,
             original_checkpoint=str(ORIGINAL),original_binding_sha256=receipt['binding_sha256'],
             original_provenance=str(archive/'run_provenance.json'),original_provenance_sha256=core.sha(archive/'run_provenance.json'),
             train_sources=['oas'],validation_sources=['oas'],train_records=binding['train_records'],
             initialization=binding['initialization'])
    core.write(out/'run_provenance.json',new)
    updated={**receipt,'binding_sha256':digest(new),'files':{n:core.sha(out/n) for n in names+['run_provenance.json']}}
    core.write(out/'formal_checkpoint.json',updated)
    core.write(core.RUN/'snapshot_verification.json',dict(status='passed',step=300000,
               source_files_verified=len(copied),model_sha256=updated['files']['model.safetensors'],
               original_receipt_sha256=core.sha(ORIGINAL/'formal_checkpoint.json'),weights_byte_identical=True))


def prepare():
    snapshot();eos.prepare()
    path=core.RUN/'plan.json';p=json.loads(path.read_text())
    for source in (EOS_SOURCE,ROOT/'scripts/downstream/run_oas300k_pairing_eos.sh',ROOT/'downstream/fixed_chain_eval.py'):
        p['sources'][str(source)]=core.sha(source)
    p.update(model='OAS-only FixedChainModel step300000, random-init training',
             length_condition='none; native capacity 154 tokens including generated EOS',
             geometry='187/154; training geometry preserved',
             comparison='76500 free-EOS same inputs/seeds/sampler/scorer, different trained capacity and objective')
    core.write(path,p)


def load(p,device):
    import pandas as pd
    from downstream.fixed_chain_eval import load as loader
    model,identity=loader(p['checkpoint'],device)
    assert identity['step']==300000 and identity['model_sha256']==p['checkpoint_sha256']
    identity.update(model_class='FixedChainModel',train_sources=['oas'],
                    first_chain_capacity=model.config.first_chain_capacity,second_chain_capacity=model.config.second_chain_capacity)
    frame=pd.read_csv(p['data'],keep_default_na=False);assert len(frame)==500
    return model,identity,frame


@contextmanager
def native_vocabulary(model):
    """Old fixed-chain checkpoints already restrict outputs to residues/EOS."""
    import torch
    allowed=torch.zeros_like(model.allowed_target)
    allowed[model.tokenizer.encode_residues('LAGVSERTIDPKQNFYMHWCXBUZO')]=True
    allowed[model.tokenizer.eos_token_id]=True
    assert torch.equal(allowed,model.allowed_target)
    yield


def generate(p,cell):
    from downstream import diffusion_edit_eval
    original=diffusion_edit_eval.sequence_vocabulary
    diffusion_edit_eval.sequence_vocabulary=native_vocabulary
    try:eos.generate(p,cell)
    finally:diffusion_edit_eval.sequence_vocabulary=original


def inputs(model,heavy,prefix):
    import torch
    from dllm.pipelines.immune_llada.data.records import BioSeqChain,CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.v3.layout import GenerationRequest
    from dllm.pipelines.immune_llada.fixed_chain.layout import FixedChainCollator
    assert len(prefix) in (0,3)
    req=GenerationRequest((BioSeqChain(heavy,'antibody_heavy'),),(('antibody_light','full'),))
    f=model.feature_args(FixedChainCollator(model.config,mode='generation')([req]))
    pos=(f['role_ids'][0].eq(CHAIN_ROLE_TO_ID['antibody_light'])&f['attention_mask'][0]).nonzero().flatten()
    assert len(pos)==model.config.second_chain_capacity==154
    assert f['input_ids'][0,pos].eq(model.tokenizer.mask_token_id).all()
    f['input_ids'][0,pos[:len(prefix)]]=torch.tensor(model.tokenizer.encode_residues(prefix),dtype=torch.long)
    target=torch.zeros_like(f['attention_mask']);target[0,pos[len(prefix):]]=True
    assert not f['input_ids'][0,pos].eq(model.tokenizer.eos_token_id).any()
    return f,target,pos


def check(p,device):
    import torch
    model,identity,frame=load(p,device)
    with native_vocabulary(model):pass
    from downstream.fixed_chain_pairing import decode as reference_decode
    from scripts.downstream.run_fixed_chain_pairing_reference import reference_input
    for row in frame.itertuples():
        for n in (0,3):inputs(model,row.h_sequence.replace('-',''),row.l_sequence.replace('-','')[:n])
    row=frame.iloc[0];h,l=row.h_sequence.replace('-',''),row.l_sequence.replace('-','')
    f,t,pos=reference_input(model,h,len(l))
    a=eos.decode(model,f,t,pos,seed=42,steps=16)
    b=reference_decode(model,f,t,pos,seed=42,steps=16)
    assert a['raw_light_token_ids']==b['raw_light_token_ids']
    cells=[]
    for cell in p['matrix']:
        prefix=l[:cell['prefix']];f,t,pos=inputs(model,h,prefix)
        alternate,alt_t,_=inputs(model,h,(prefix+'A'*250)[:len(prefix)])
        assert all(torch.equal(v,alternate[k]) for k,v in f.items()) and torch.equal(t,alt_t)
        a=eos.decode(model,f,t,pos,seed=42,steps=cell['steps'])
        assert a['raw_light_token_ids'][:len(prefix)]==model.tokenizer.encode_residues(prefix)
        cells.append(dict(**cell,status=a['status'],length=a.get('length')))
    assert a==eos.decode(model,f,t,pos,seed=42,steps=cell['steps'])
    core.write(core.RUN/f'{device}_checks.json',dict(status='passed',identity=identity,
               layouts_checked=1000,sampler_parity=True,deterministic=True,no_reference_length=True,cells=cells))
    print('CHECK PASSED',device,flush=True)


eos.inputs=inputs
core.prepare,core.load,core.check,core.generate=prepare,load,check,generate

if __name__=='__main__':core.main()
