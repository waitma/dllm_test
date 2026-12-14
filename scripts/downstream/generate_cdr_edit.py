"""Generate selected CDR spans from a frozen diffusion/edit experiment.

Activate pllm; python THIS_FILE --run ABS_RUN --input ABS_JSONL --output ABS_NEW_JSONL.
Default policy requires validation_report.json. For explicitly experimental
use, pass --policy frozen-candidate. Input lines contain id, heavy, light and
targets=[{chain:"heavy"|"light",start:0,end:10,name:"H3"}]. Coordinates are
zero-based with end EXCLUSIVE; target letters can be X and are always hidden.
No reference target sequence is required. Known framework and lengths stay fixed.
"""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path('/project_c20250601/251105016/project/dllm_test')
sys.path.insert(0,str(ROOT))


def normalize(rows,first_capacity,second_capacity):
    result=[]
    for row in rows:
        current={**row,'heavy':''.join(row['heavy'].split()).upper(),
                 'light':''.join(row.get('light','').split()).upper()}
        for chain,capacity in [('heavy',first_capacity),('light',second_capacity)]:
            seq=current[chain]
            if len(seq)>=capacity or not set(seq)<=set('ACDEFGHIKLMNPQRSTVWYXBUZO'):
                raise ValueError('Invalid sequence or capacity for '+chain)
        if not current['heavy'] or not row.get('targets'):raise ValueError('Heavy and target spans required')
        occupied=set()
        for t in row['targets']:
            chain=t['chain'];start,end=t['start'],t['end']
            if chain not in ('heavy','light') or type(start) is not int or type(end) is not int:
                raise ValueError('Invalid chain or integer coordinates')
            if not 0<=start<end<=len(current[chain]):raise ValueError('Target outside supplied chain')
            for pos in range(start,end):
                if (chain,pos) in occupied:raise ValueError('Overlapping target spans')
                occupied.add((chain,pos))
        current['placeholder']={chain:''.join('A' if (chain,i) in occupied else aa
            for i,aa in enumerate(current[chain])) for chain in ('heavy','light')}
        result.append(current)
    return result


def build_inputs(model,rows,device):
    import torch
    from dllm.pipelines.immune_llada.data.records import BioSeqChain,BioSeqRecord,CHAIN_ROLE_TO_ID
    from dllm.pipelines.immune_llada.fixed_chain.full_token_mlm import FullTokenMLMCollator
    roles={'heavy':'antibody_heavy','light':'antibody_light'}
    normalized=normalize(rows,model.config.first_chain_capacity,model.config.second_chain_capacity)
    records=[BioSeqRecord([BioSeqChain(r['placeholder'][c],roles[c]) for c in ('heavy','light') if r[c]],
        task_type='antibody',source='cdr_edit_inference') for r in normalized]
    batch=FullTokenMLMCollator(model.config,hide_relation=True)(records)
    f={k:v.clone().to(device) for k,v in model.feature_args(batch).items()}
    target=torch.zeros_like(f['input_ids'],dtype=torch.bool)
    for i,row in enumerate(normalized):
        for span in row['targets']:
            chosen=f['role_ids'][i].eq(CHAIN_ROLE_TO_ID[roles[span['chain']]])
            chosen&=f['position_ids'][i].ge(span['start']+1)&f['position_ids'][i].le(span['end'])
            chosen&=f['attention_mask'][i]
            assert int(chosen.sum())==span['end']-span['start']
            target[i]|=chosen
    f['input_ids'].masked_fill_(target,model.tokenizer.mask_token_id)
    return f,target,normalized


def main():
    import torch
    from scripts.downstream.run_cdr_edit_rounds import verified,module,Oracle
    from downstream.cdr_edit_search import sample as full
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('run','input','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--policy',choices=['validated','frozen-candidate','baseline'],default='validated')
    p.add_argument('--efficient',action='store_true');p.add_argument('--precision',choices=['bf16','fp32'],default='bf16')
    p.add_argument('--device',default='cuda:0');p.add_argument('--seed',type=int,default=42)
    args=p.parse_args();assert all(getattr(args,n).is_absolute() for n in ('run','input','output'))
    torch.set_num_threads(4);plan=verified(args)
    if args.policy=='baseline':config=dict(kind='baseline')
    elif args.policy=='frozen-candidate':config=json.loads((args.run/'selection.json').read_text())['selected'][0]['config']
    else:
        report=json.loads((args.run/'validation_report.json').read_text())
        assert report['status']=='passed' and report['model_sha']==plan['snapshot']['model_sha256']
        config=report['config']
    sampler=full
    if args.efficient:
        qualification=json.loads((args.run/'efficiency_qualification.json').read_text())
        assert qualification['status']=='passed' and qualification['config']==config
        from downstream.cdr_edit_efficient import sample as sampler
    bound=module(args.run/'bound_diffusion_eval.py','_cdr_generate_bound')
    model,identity=bound.load(args.run/'checkpoint',args.device)
    rows=[json.loads(line) for line in args.input.read_text().splitlines() if line.strip()]
    if not rows:raise ValueError('No inputs')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    cast=torch.autocast('cuda',dtype=torch.bfloat16) if args.device.startswith('cuda') and args.precision=='bf16' else nullcontext()
    with args.output.open('x') as out,bound.sequence_vocabulary(model),torch.inference_mode(),cast:
        for offset in range(0,len(rows),16):
            chunk=rows[offset:offset+16];f,target,normalized=build_inputs(model,chunk,args.device)
            cases=[dict(case_id=str(r.get('id',offset+i))) for i,r in enumerate(chunk)]
            oracle=Oracle(model,f,target,cases,None)
            result,meta=sampler(oracle,f['input_ids'],target,model.tokenizer.mask_token_id,config,
                                [args.seed+offset+i for i in range(len(chunk))])
            assert torch.equal(result[~target],f['input_ids'][~target])
            for i,row in enumerate(normalized):
                predicted=[model.tokenizer.token(int(t)) for t in result[i,target[i]]]
                # Native target positions are ordered heavy, then light; map
                # supplied spans by role/position rather than input-list order.
                generated={c:list(row[c]) for c in ('heavy','light')};cursor=0
                for chain in ('heavy','light'):
                    points=sorted(pos for span in row['targets'] if span['chain']==chain for pos in range(span['start'],span['end']))
                    for point in points:generated[chain][point]=predicted[cursor];cursor+=1
                output=dict(id=row.get('id',offset+i),heavy=''.join(generated['heavy']),light=''.join(generated['light']),
                    loops=[{**span,'sequence':''.join(generated[span['chain']][span['start']:span['end']])} for span in row['targets']],
                    model_step=identity['step'],model_sha=identity['model_sha256'],config=config,
                    policy=args.policy,forward_calls=oracle.counts[i],seed=args.seed+offset+i,context_unchanged=True)
                out.write(json.dumps(output)+'\n')
    print(str(args.output),flush=True)


if __name__=='__main__':main()
