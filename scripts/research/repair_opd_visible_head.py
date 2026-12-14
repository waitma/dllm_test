"""In pllm: python -m scripts.research.repair_opd_visible_head --source /absolute/full_epoch --out /absolute/repair."""
import argparse
import copy
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import torch
from torch.nn import functional as F

from dllm.pipelines.immune_llada.data.records import BioSeqRecord
from scripts.research.bert_mlm_data import CompleteEpochBatchSampler, IndexedPreparedDataset, sha, write_json
from scripts.research.eval_full_ab_opd import correction_panel
from scripts.research.gdpa1_reference import DATA
from scripts.research.train_bert_onestep_opd import (
    AMINO_ACIDS, OPDRecipe, load_student_and_data_tools, one_step_state, visible_correct_mask,
)
from scripts.research.train_full_ab_opd import antibody_view, site_weights


def save_inference_state(directory, plan, log):
    steps = [json.loads(line)['step'] for line in log.read_text().splitlines()]
    if steps != list(range(1,plan['steps']+1)):
        raise ValueError('Incomplete head training log')
    write_json(directory/'state.json',dict(step=steps[-1],head_updates=steps[-1],
               records_seen=steps[-1]*plan['batch'],source_checkpoint=plan['source'],
               source_sha256=plan['source_sha256'],snapshot_type='inference'))


def update_head(student, reference, optimizer, collator, train, ids, aa, seed, error_weight):
    raw=collator(antibody_view([train[i] for i in ids]))
    rng=torch.Generator(device=aa.device).manual_seed(seed)
    state,clean,mask,error=one_step_state(student,raw,aa,rng,.25,.5)
    keep=visible_correct_mask(state,clean,aa)
    scores,h=student.denoise(**student.feature_args(state),output_hidden_states=True)
    wm,we,wk=site_weights(int(mask.sum()),int(error.sum()),int(keep.sum()),error_weight)
    loss=scores[:,:,aa].sum()*0.
    for kind,group,w in (('keep',keep,wk),('mask',mask,wm),('error',error,we)):
        if not group.any():continue
        z=scores[group].float()
        loss+=w*F.cross_entropy(z,clean[group],reduction='sum')
        if kind=='keep':continue
        # The previous full-epoch head supplies its soft alternatives on the same features.
        with torch.no_grad():
            ref=reference(h[group])[:,aa].float()
            if kind=='error':
                ref=ref.masked_fill(state['input_ids'][group][:,None].eq(aa),-torch.inf)
            q=ref.softmax(-1)
        logp=F.log_softmax(z[:,aa],dim=-1)
        kl=(torch.special.xlogy(q,q)-q*logp).sum()
        loss+=w*kl
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(student.backbone.lm_head.parameters(),1.,error_if_nonfinite=True)
    optimizer.step()
    return dict(loss=float(loss.detach()),grad_norm=float(norm),mask=int(mask.sum()),error=int(error.sum()),keep=int(keep.sum()))


def fit_head(student, collator, train, out, plan):
    device=next(student.parameters()).device
    aa=torch.tensor(student.tokenizer.encode_residues(AMINO_ACIDS),device=device)
    head=student.backbone.lm_head
    reference=copy.deepcopy(head).requires_grad_(False)
    head.requires_grad_(True)
    optimizer=torch.optim.AdamW(head.parameters(),lr=plan['lr'],weight_decay=.01)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,plan['steps'],eta_min=plan['lr']*.1)
    batches=CompleteEpochBatchSampler(len(train),plan['batch'],0,1,plan['seed'],0,max_batches=plan['steps'])
    with (out/'head_fit.jsonl').open('w') as log:
        for step,ids in enumerate(batches,1):
            metrics=update_head(student,reference,optimizer,collator,train,ids,aa,plan['seed']+step,plan.get('error_weight',2.))
            schedule.step()
            print(json.dumps(dict(step=step,**metrics)),file=log,flush=True)
    tmp=out/'checkpoint.pending'
    student.save_pretrained(tmp)
    save_inference_state(tmp,plan,out/'head_fit.jsonl')
    tmp.rename(out/'checkpoint')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--error-weight',type=int,choices=(1,2),help='Weight of one wrong visible site relative to one correct site (new runs default to 1)')
    args=parser.parse_args()
    source,out=args.source.resolve(),args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/'repair.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(source,out,args.error_weight)


def run(source,out,requested_weight):
    source_plan=json.loads((source/'plan.json').read_text())
    state=json.loads((source/'training_complete.json').read_text())
    original=Path(state['checkpoint'])
    data=source/'data'
    audit=json.loads((data/'audit.json').read_text())
    if (state['records_seen']!=source_plan['records'] or state['batch_cursor']!=source_plan['total_batches']
            or sha(data/'index.json')!=source_plan['index_sha256'] or sha(data/'heldout_512.json')!=audit['heldout_sha256']
            or sha(DATA)!=audit['gdpa1_sha256'] or sha(Path(source_plan['parent'])/'model.safetensors')!=source_plan['parent_sha256']):
        raise ValueError('Original run or frozen data incomplete')
    plan=dict(source=str(original),source_sha256=sha(original/'model.safetensors'),batch=32,steps=384,
              seed=20261243,lr=.0001,index_sha256=source_plan['index_sha256'],method='visible_head_repair_v1')
    previous=json.loads((out/'plan.json').read_text()) if (out/'plan.json').exists() else {}
    error_weight=requested_weight if requested_weight is not None else (previous.get('error_weight',2) if previous else 1)
    if not previous or 'error_weight' in previous or error_weight!=2:
        plan['error_weight']=error_weight
    if previous and previous!=plan:
        raise ValueError('Repair plan differs from previous run')
    write_json(out/'plan.json',plan)
    device=torch.device('cuda')
    torch.manual_seed(plan['seed'])
    load=lambda path:load_student_and_data_tools(path,OPDRecipe(),device)
    student,collator,_,_=load(original)
    student.eval().requires_grad_(False)
    if not (out/'checkpoint').exists():
        train=IndexedPreparedDataset(data/'index.json','train')
        fit_head(student,collator,train,out,plan)
    elif not (out/'checkpoint/state.json').exists():
        save_inference_state(out/'checkpoint',plan,out/'head_fit.jsonl')
    # Reload the actual exported model through its native entrypoint and verify every tensor.
    repaired=load(out/'checkpoint')[0].eval().requires_grad_(False)
    del student
    original_model=load(original)[0].eval().requires_grad_(False)
    updated=repaired.state_dict()
    changes=[k for k,v in original_model.state_dict().items() if not torch.equal(v,updated[k])]
    if not changes or any(not k.startswith('backbone.lm_head.') for k in changes):
        raise RuntimeError(f'Unexpected changes in export: {changes}')
    write_json(out/'weights.json',dict(changed=changes))
    del original_model
    parent=load(Path(source_plan['parent']))[0].eval().requires_grad_(False)
    for name,seed in [('correction_512',20261231),('correction_full_valid',20261233)]:
        dest=out/(name+'.json')
        if dest.exists():continue
        if name=='correction_512':
            records=[BioSeqRecord.from_prepared_dict(r) for r in json.loads((data/'heldout_512.json').read_text())]
        else:
            records=IndexedPreparedDataset(data/'index.json','valid')
        results=correction_panel(parent,repaired,collator,records,seed)
        before=json.loads((source/'final_eval'/dest.name).read_text())
        for group in ('mask','error','visible_correct'):
            a,b=results['scores']['parent'][group],before['scores']['parent'][group]
            if (a['sites'],a['correct'])!=(b['sites'],b['correct']):
                raise RuntimeError('Parent reference on fixed inputs changed')
        results['scores']['before_repair']=before['scores']['final']
        write_json(dest,results)
        print(name,results['scores']['final'],flush=True)
    del parent,repaired
    torch.cuda.empty_cache()
    if not (out/'gdpa1.json').exists():
        pending=out/'gdpa1.pending.json'
        with (out/'gdpa1.log').open('a') as log:
            subprocess.run([sys.executable,'-Bu','-m','scripts.research.eval_ab_opd_multi',
                            '--ckpt','repaired='+str(out/'checkpoint'),'--out',str(pending)],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
        gdpa=json.loads((source/'final_eval/gdpa1.json').read_text())
        write_json(out/'gdpa1.json',dict(parent=gdpa['parent'],before_repair=gdpa['final'],
                                          repaired=json.loads(pending.read_text())['repaired']))
        pending.unlink()
    write_json(out/'complete.json',dict(checkpoint=str(out/'checkpoint'),head_updates=plan['steps'],
                                        training_records=plan['steps']*plan['batch'],changed_tensors=changes))


if __name__=='__main__':
    main()
